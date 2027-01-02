// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Clap CLI Argument Definitions (`onecat` subcommands).

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use onecat_plan::{
    DEFAULT_PREFIX_STATE_VRAM_RATIO, DEFAULT_SCHEDULE_CONSERVATIVENESS, HybridCheckpointLevelKind,
    PdRole, QsaIndexMode, RadixEvictionPolicyKind, SchedulePolicyKind, SchedulerPolicyConfig,
    ShortPromptChunking, TopologyConfig,
};

use crate::mixed_load_args::MixedLoadArgs;
use crate::stage_args::StageArgs;

/// SGLang-aligned scheduler & unified prefix-cache CLI knobs shared across `plan`, `bench`, and `serve`.
#[derive(Args, Debug, Clone)]
pub(crate) struct SchedulerCliArgs {
    /// Short PP coalescing deadline and bounded prefill bursts for interactive serving.
    #[arg(long)]
    pub(crate) interactive_pp: bool,
    /// Stage-0 hybrid suffix / prompt-lookup drafting layered in front of DSpark5 (extends
    /// long-context recall beyond DSpark5's 256-token ring with zero extra GPU FLOPs).
    #[arg(long)]
    pub(crate) hybrid_suffix_draft: bool,
    /// Waiting-queue scheduling policy: `lpm` (Longest Prefix Match, default) or `fcfs`.
    #[arg(long, default_value = "lpm")]
    pub(crate) schedule_policy: String,
    /// Prefix state-checkpoint eviction policy: `state_cost` (FlashStates, default) or `lru`.
    #[arg(long, default_value = "state_cost")]
    pub(crate) radix_eviction_policy: String,
    /// Multi-turn hybrid checkpoint retention level: `minimal`, `fork_endpoint` (default), or `chunked`.
    #[arg(long, default_value = "fork_endpoint")]
    pub(crate) hybrid_checkpoints_level: String,
    /// Admission KV watermark conservativeness multiplier in [0.0, 4.0] (default: 1.0).
    #[arg(long, default_value_t = DEFAULT_SCHEDULE_CONSERVATIVENESS)]
    pub(crate) schedule_conservativeness: f32,
    /// Upper bound on post-headroom VRAM for hybrid/SWA prefix snapshots [0.05, 0.55] (default: 0.50).
    /// GDN also reserves at least 75% for KV and respects context and slot limits.
    #[arg(long, default_value_t = DEFAULT_PREFIX_STATE_VRAM_RATIO)]
    pub(crate) prefix_state_vram_ratio: f32,
    /// Disaggregated Prefill/Decode cluster role: `colocated` (default), `prefill`, or `decode`.
    #[arg(long, default_value = "colocated")]
    pub(crate) pd_role: String,
    /// Opt in to the compact Same-GPU Mini-PD Prefill Lane: reduce private Mini-PD scratch and
    /// start a lone long prompt on the main stream while keeping the restricted chunk size.
    #[arg(long)]
    pub(crate) compact_prefill_lane: bool,
    /// QSA page index storage: `replicated-fp16` (default), `sharded-fp16`, or `sharded-int8`.
    /// Shards need TP2 or TP4 and free index VRAM for KV. INT8 also rounds the index.
    #[arg(long, default_value = "replicated-fp16")]
    pub(crate) qsa_index: String,
    /// Opt in to the Same-GPU Mini-PD Prefill Lane (CUDA 12.5+ Green Context SM partitioning).
    /// Off by default so every prompt prefills on the main stream and the lane VRAM reserve stays
    /// in the KV pool.
    #[arg(long, conflicts_with = "no_prefill_lane")]
    pub(crate) prefill_lane: bool,
    /// Explicitly keep the Same-GPU Mini-PD Prefill Lane disabled (compatibility alias; already
    /// off by default).
    #[arg(long)]
    pub(crate) no_prefill_lane: bool,
    /// Prefill chunk (tokens) for short prompts; needs --short-prompt-threshold and must not
    /// exceed the prefill chunk the plan resolves. Aimed at pipeline parallelism (--pp > 1), where
    /// short prompts can finish sooner in small chunks; long prompts keep the full
    /// --prefill-chunk. Omitted: every prompt uses --prefill-chunk.
    #[arg(long)]
    pub(crate) short_prompt_chunk: Option<usize>,
    /// Longest prompt (tokens, all prompt tokens count) that is prefilled in --short-prompt-chunk
    /// pieces; needs --short-prompt-chunk.
    #[arg(long)]
    pub(crate) short_prompt_threshold: Option<usize>,
    #[command(flatten)]
    pub(crate) mixed_load: MixedLoadArgs,
    /// Lockstep Attention Data-Parallel replica groups (`1` = standard TP, `2` = DP2xTP4).
    #[arg(long, default_value_t = 1)]
    pub(crate) dp: usize,
    /// Global Expert-Parallel shard count spanning lockstep ranks (`1` = disabled, `8` = EP8).
    #[arg(long, default_value_t = 1)]
    pub(crate) ep: usize,
    /// L3 NVMe KV cache capacity in GiB (`0.0` disables L3 NVMe tiering).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) l3_nvme_gb: f32,
    /// Disable fast intra-node cross-DP KV migration when running lockstep DP > 1.
    #[arg(long)]
    pub(crate) no_dp_kv_migrate: bool,
    /// Enforce pure Prefill/Decode phase separation (disable mixed chunked-prefill steps).
    #[arg(long)]
    pub(crate) phase_separated_only: bool,
}

impl SchedulerCliArgs {
    #[cfg(test)]
    pub(crate) fn into_policy_config(self) -> anyhow::Result<SchedulerPolicyConfig> {
        self.into_policy_config_with_hicache(None)
    }

    pub(crate) fn into_policy_config_with_hicache(
        self,
        hicache_gb: Option<f32>,
    ) -> anyhow::Result<SchedulerPolicyConfig> {
        if let Some(v) = hicache_gb
            && (!v.is_finite() || v < 0.0)
        {
            anyhow::bail!("--hicache-gb must be a finite non-negative value, got {v}");
        }
        // Omitting `--hicache-gb` keeps lazy-pinned State-Only L2 auto-enabled; passing
        // `--hicache-gb 0` explicitly disables ALL L2 offload (both KV and prefix state).
        let auto_l2_state_pool = !matches!(hicache_gb, Some(v) if v <= 0.0);
        let cfg = SchedulerPolicyConfig {
            interactive_pp: self.interactive_pp,
            hybrid_suffix_draft: self.hybrid_suffix_draft,
            schedule_policy: SchedulePolicyKind::parse_str(&self.schedule_policy)?,
            radix_eviction_policy: RadixEvictionPolicyKind::parse_str(&self.radix_eviction_policy)?,
            hybrid_checkpoints_level: HybridCheckpointLevelKind::parse_str(
                &self.hybrid_checkpoints_level,
            )?,
            schedule_conservativeness: self.schedule_conservativeness,
            prefix_state_vram_ratio: self.prefix_state_vram_ratio,
            pd_role: PdRole::parse_str(&self.pd_role)?,
            compact_prefill_lane: self.compact_prefill_lane,
            qsa_index: QsaIndexMode::parse_str(&self.qsa_index)?,
            auto_l2_state_pool,
            prefill_lane: (self.prefill_lane || self.compact_prefill_lane) && !self.no_prefill_lane,
            short_prompt_chunking: ShortPromptChunking::from_flags(
                self.short_prompt_chunk,
                self.short_prompt_threshold,
            )?,
            decode_yield_rounds: self.mixed_load.decode_yield_rounds,
            prefill_burst_chunks: self.mixed_load.prefill_burst_chunks,
            gather_prompts: !self.mixed_load.no_gather_prompts,
            topology: TopologyConfig {
                dp_size: self.dp,
                ep_size: self.ep,
                dp_kv_migrate: !self.no_dp_kv_migrate,
                dp_kv_migrate_min_tokens: 4096,
                l3_nvme_gb: self.l3_nvme_gb,
                phase_separated_only: self.phase_separated_only,
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "onecat",
    version,
    about = "1CatRT — Pure Rust + AOT CUDA SM70 (Tesla V100) Inference Engine"
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Commands,
}

#[derive(Subcommand, Debug)]
pub(crate) enum CacheAction {
    /// List cached `.1cw` weight packs with rank counts and disk usage.
    Ls {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
    /// Remove all cached `.1cw` weight packs.
    Clear {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
}

/// Prefix construction strategy across `--prefill-lens` tiers in `onecat bench`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BenchPrefixMode {
    /// Distinct per-tier, per-stream prefixes so each tier measures cold prefill without prior KV reuse.
    Cold,
    /// Shared per-stream prefix across tiers to explicitly benchmark RadixCache prefix hits.
    Warm,
}

impl BenchPrefixMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Warm => "warm",
        }
    }
}

/// Optional native GPU AudioTower & external ASR/TTS bridge CLI flags for `onecat serve`.
#[derive(Args, Debug, Clone)]
pub(crate) struct AudioCliArgs {
    /// Optional external ASR bridge URL for `/v1/realtime` audio transcription (OpenAI `/v1/audio/transcriptions`).
    #[arg(long)]
    pub(crate) audio_asr_url: Option<String>,
    /// Optional external TTS bridge URL for `/v1/realtime` audio output (OpenAI `/v1/audio/speech`).
    #[arg(long)]
    pub(crate) audio_tts_url: Option<String>,
    /// Local Whisper encoder/decoder checkpoint directory for native GPU `AudioTower`.
    #[arg(long)]
    pub(crate) audio_whisper_dir: Option<PathBuf>,
    /// Local Ultravox audio-to-LLM projector checkpoint directory for native GPU `AudioTower`.
    #[arg(long)]
    pub(crate) audio_projector_dir: Option<PathBuf>,
    /// CUDA device ordinal for the dedicated GPU `AudioTower` worker (default: last engine device).
    #[arg(long)]
    pub(crate) audio_device: Option<i32>,
}

impl AudioCliArgs {
    pub(crate) fn into_bridge_config(self) -> onecat_serve::realtime_audio::AudioBridgeConfig {
        onecat_serve::realtime_audio::AudioBridgeConfig {
            asr_url: self.audio_asr_url.filter(|s| !s.trim().is_empty()),
            tts_url: self.audio_tts_url.filter(|s| !s.trim().is_empty()),
            whisper_dir: self.audio_whisper_dir,
            projector_dir: self.audio_projector_dir,
            audio_device_id: self.audio_device,
        }
    }
}

#[derive(Subcommand, Debug)]
pub(crate) enum Commands {
    /// Render MiniMax-H3-Image INT8 or NVFP4 prompts as PNG files on V100 GPUs.
    Image(crate::image::ImageArgs),
    /// Render MiniMax-H3 Ref2VA 8-step Turbo videos + native 32 kHz stereo audio on V100 GPUs.
    Video(crate::video::VideoArgs),
    /// Probe all V100 GPUs, verify C ABI, SM clocks, ECC, and NVLink full-mesh topology.
    Doctor {
        #[arg(long, default_value_t = 1200)]
        min_sm_clock: i32,
        /// Emit machine-readable JSON diagnostics (for 1Cat Studio & automation).
        #[arg(long)]
        json: bool,
    },

    /// Resolve and print the deterministic 10-line SM70ExecutionPlan without loading weights.
    Plan {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        pack_dir: Option<PathBuf>,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        dflash2_dir: Option<PathBuf>,
        #[arg(long)]
        dspark_dir: Option<PathBuf>,
        #[arg(long)]
        embed_from: Option<PathBuf>,
        /// llama.cpp `mmproj-*.gguf` vision projector packed with a GGUF `--model` (image input).
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Shard `embed_tokens.weight` across TP ranks (`[V/tp, H]`) when auto-packing supported
        /// families (Mistral 5, Qwen4-MoE) to reduce per-GPU VRAM on tight TP setups.
        #[arg(long)]
        shard_embed: bool,
        #[command(flatten)]
        stage: StageArgs,
        /// Pipeline stage whose plan is printed (default: 0). When given, a pack has to be the
        /// one of that stage.
        #[arg(long)]
        pp_stage: Option<usize>,
        #[arg(long, value_delimiter = ',')]
        devices: Vec<i32>,
        /// Maximum context length (default: auto-resolved from model config capped by KV VRAM).
        #[arg(long)]
        max_context: Option<usize>,
        /// Maximum concurrent active sequences (default: VRAM-aware auto, up to 64).
        #[arg(long)]
        max_concurrency: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        prefill_chunk: usize,
        /// KV codec: fp16, int8, fp8, nvfp4, tq4_nc, or k8v4 (K INT8 + V NVFP4, global layers only).
        #[arg(long, default_value = "fp16")]
        kv_codec: String,
        #[arg(long, default_value_t = 0.90)]
        gpu_memory_util: f32,
        /// Optional minimum SM clock threshold in MHz (omitted: warn only, never refuse idle P8 GPUs).
        #[arg(long)]
        min_sm_clock: Option<i32>,
        /// Draft width (default 7 with DFlash2, 4 otherwise). Set 0 to opt out.
        #[arg(long)]
        mtp_steps: Option<usize>,
        /// Unified L2 pinned CPU RAM budget in GiB for HiCache + Active Sparse Host KV (omitted: auto lazy State-Only L2; 0 disables all L2 offload).
        #[arg(long)]
        hicache_gb: Option<f32>,
        /// Disable adaptive dynamic speculative width (force fixed-K draft steps).
        #[arg(long)]
        no_spec_dynamic: bool,
        /// Turn the prefix cache off.
        #[arg(long)]
        no_prefix_cache: bool,
        #[arg(long)]
        no_strict: bool,
        /// Emit machine-readable JSON execution plan (for 1Cat Studio preflight).
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        scheduler: SchedulerCliArgs,
    },

    /// Generate the DeepSeek-V4.1 Engram sidecar set (engram_hash / engram_small safetensors
    /// and per-layer `engram-XX.rows` + `.json`) from a HuggingFace checkpoint (#1887).
    Engram {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Engram layer ids (default: `engram_layer_ids` from the model's config.json).
        #[arg(long, value_delimiter = ',')]
        layers: Vec<usize>,
        /// Skip the rows read-back CRC verification after writing.
        #[arg(long)]
        no_verify: bool,
    },

    /// Pack a HuggingFace Safetensors directory or GGUF file into `.1cw` v1 rank files (pure Rust).
    Pack {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[command(flatten)]
        stage: StageArgs,
        #[arg(long, default_value_t = 0)]
        pp_stage: usize,
        #[arg(long)]
        layer_split: Option<String>,
        #[arg(long)]
        dflash2_dir: Option<PathBuf>,
        #[arg(long)]
        dspark_dir: Option<PathBuf>,
        #[arg(long)]
        embed_from: Option<PathBuf>,
        /// llama.cpp `mmproj-*.gguf` vision projector packed with a GGUF `--model` (image input).
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long)]
        qpn2: bool,
        #[arg(long)]
        no_dedup_replicated: bool,
        /// Shard `embed_tokens.weight` across TP ranks (`[V/tp, H]`) for supported families
        /// (Mistral 5, Qwen4-MoE) to reduce per-GPU VRAM on tight TP setups.
        #[arg(long)]
        shard_embed: bool,
        /// Refresh only `tokenizer.json` / `tokenizer_config.json` / `pack_meta.json` in an
        /// existing GGUF `.1cw` pack directory without re-packing weights.
        #[arg(long)]
        refresh_tokenizer: bool,
    },

    /// Rebalance existing PP `.1cw` stage directories into a new layer split without HF re-packing.
    RebalancePp {
        #[arg(long, num_args = 1.., value_delimiter = ',', required = true)]
        sources: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        pp_stage: usize,
        #[arg(long)]
        start_layer: usize,
        #[arg(long)]
        end_layer: usize,
        #[arg(long, default_value_t = 4)]
        tp: usize,
        /// Source index whose non-layer tensors are kept (`-1` omits all non-layer tensors).
        /// When omitted, stage 0 keeps `embed_tokens`, the final PP stage keeps `lm_head`/`norm`/
        /// `mtp`/`dspark`/`dflash2`, and intermediate stages keep none.
        #[arg(long, allow_hyphen_values = true)]
        keep_non_layer_from: Option<i32>,
        /// Row-shard replicated `embed_tokens` / `dflash2.embed_tokens` across TP ranks.
        #[arg(long)]
        shard_embed_tokens: bool,
        /// Column-shard replicated `dflash2.fc.weight` across TP ranks.
        #[arg(long)]
        shard_dflash2_fc: bool,
        /// Row-shard replicated `dflash2.layers.*.{attention,mlp}_conv.kernel_projection.weight`.
        #[arg(long)]
        shard_dflash2_conv: bool,
    },

    /// Audit compiled SM70 CUDA library via `cuobjdump` for zero local/stack spill & register caps.
    AuditPtx {
        artifact: PathBuf,
        #[arg(long)]
        strict: bool,
        #[arg(long, default_value = "auto")]
        arch: String,
        #[arg(long, default_value_t = 128)]
        max_regs: u64,
        #[arg(long, default_value_t = 0)]
        max_lmem: u64,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Run HTTP quality checks or a local bench. Supply --baseline-json to check regressions.
    Verify {
        #[arg(long)]
        binary: Option<PathBuf>,
        #[arg(long)]
        models_root: Option<PathBuf>,
        #[arg(long)]
        packs_root: Option<PathBuf>,
        #[arg(long)]
        base_url: Option<String>,
        /// Optional cold server URL paired with `--base-url` when running `--prefix-contract`.
        #[arg(long, requires = "prefix_contract")]
        cold_base_url: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Bench requires expected_token_prefix and decode_tps, with optional ms_per_round.
        /// HTTP requires prompts with name and tps for math, code, zh and niah.
        #[arg(long)]
        baseline_json: Option<PathBuf>,
        #[arg(long, default_value_t = 3.0)]
        max_regression_pct: f64,
        #[arg(long, default_value_t = 20.0)]
        max_ready_s: f64,
        #[arg(long, default_value_t = 1500)]
        min_sm_mhz: i32,
        #[arg(long)]
        tp: Option<usize>,
        #[arg(long)]
        skip_hw_check: bool,
        /// Forward fixed speculative width to the local bench process.
        #[arg(long, conflicts_with = "base_url")]
        no_spec_dynamic: bool,
        /// Run the normal-path prefix-cache numerical contract (preserving 1008/1072/1136 hits).
        #[arg(long, requires = "base_url")]
        prefix_contract: bool,
        /// Max allowed |Δlogprob| on real-domain cold-vs-warm probes under `--prefix-contract`.
        #[arg(long, default_value_t = 0.02)]
        max_prefix_logprob_delta: f64,
        #[arg(long, alias = "out-json")]
        json_out: Option<PathBuf>,
    },

    /// Inspect or clear the transparent `.1cw` weight pack cache (`~/.cache/1cat/packs`).
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },

    /// Measure startup breakdown, prefill tok/s, decode tok/s, and greedy determinism check.
    Bench {
        #[arg(long)]
        pack_dir: Option<PathBuf>,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        dflash2_dir: Option<PathBuf>,
        #[arg(long)]
        dspark_dir: Option<PathBuf>,
        #[arg(long)]
        embed_from: Option<PathBuf>,
        /// llama.cpp `mmproj-*.gguf` vision projector packed with a GGUF `--model` (image input).
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Shard `embed_tokens.weight` across TP ranks (`[V/tp, H]`) when auto-packing supported
        /// families (Mistral 5, Qwen4-MoE) to reduce per-GPU VRAM on tight TP setups.
        #[arg(long)]
        shard_embed: bool,
        #[arg(long)]
        model: PathBuf,
        #[command(flatten)]
        stage: StageArgs,
        #[arg(long, default_value_t = 0)]
        pp_stage: usize,
        #[arg(long)]
        pp_master: Option<String>,
        #[arg(long, value_delimiter = ',')]
        devices: Vec<i32>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![1024usize, 4096, 16384])]
        prefill_lens: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        decode_steps: usize,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        /// Engine resource concurrency cap for KV/GDN/CUDA-graph budgeting (default: max(concurrency, 16); must be >= --concurrency).
        #[arg(long)]
        max_concurrency: Option<usize>,
        /// Maximum context length (default: auto-resolved from model config capped by KV VRAM).
        #[arg(long)]
        max_context: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        prefill_chunk: usize,
        /// KV codec: fp16, int8, fp8, nvfp4, tq4_nc, or k8v4 (K INT8 + V NVFP4, global layers only).
        #[arg(long, default_value = "fp16")]
        kv_codec: String,
        #[arg(long, default_value_t = 0.90)]
        gpu_memory_util: f32,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        /// Draft width (default 7 with DFlash2, 4 otherwise). Set 0 to opt out.
        #[arg(long)]
        mtp_steps: Option<usize>,
        /// Unified L2 pinned CPU RAM budget in GiB for HiCache + Active Sparse Host KV (omitted: auto lazy State-Only L2; 0 disables all L2 offload).
        #[arg(long)]
        hicache_gb: Option<f32>,
        /// Disable adaptive dynamic speculative width (force fixed-K for regression benchmarks).
        #[arg(long)]
        no_spec_dynamic: bool,
        /// Turn the prefix cache off.
        #[arg(long)]
        no_prefix_cache: bool,
        #[arg(long)]
        no_cudagraph: bool,
        #[arg(long)]
        no_repack_qpn2: bool,
        #[arg(long)]
        no_strict: bool,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = -1)]
        top_k: i32,
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Prefix strategy across --prefill-lens tiers: `cold` isolates each tier from prior KV cache; `warm` reuses per-stream prefixes to measure cache hits.
        #[arg(long, value_enum, default_value_t = BenchPrefixMode::Cold)]
        prefix_mode: BenchPrefixMode,
        /// Optional low-overhead CUDA Event GPU breakdown timing for speculative draft vs target verify (off by default).
        #[arg(long)]
        spec_gpu_timing: bool,
        #[command(flatten)]
        scheduler: SchedulerCliArgs,
    },

    /// Launch OpenAI/Anthropic/Responses HTTP/SSE serving endpoint (/health, /ready, /v1/*, /metrics).
    Serve {
        /// Always emit the terminal usage chunk in streaming responses even when the client omits stream_options.include_usage (1Cat-vLLM v1 --enable-force-include-usage parity).
        #[arg(long)]
        force_include_usage: bool,
        #[arg(long)]
        pack_dir: Option<PathBuf>,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        dflash2_dir: Option<PathBuf>,
        #[arg(long)]
        dspark_dir: Option<PathBuf>,
        #[arg(long)]
        embed_from: Option<PathBuf>,
        /// llama.cpp `mmproj-*.gguf` vision projector packed with a GGUF `--model` (image input).
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Shard `embed_tokens.weight` across TP ranks (`[V/tp, H]`) when auto-packing supported
        /// families (Mistral 5, Qwen4-MoE) to reduce per-GPU VRAM on tight TP setups.
        #[arg(long)]
        shard_embed: bool,
        #[arg(long)]
        model: PathBuf,
        #[arg(long, alias = "served-model-name")]
        served_name: Option<String>,
        #[command(flatten)]
        stage: StageArgs,
        #[arg(long, default_value_t = 0)]
        pp_stage: usize,
        #[arg(long)]
        pp_master: Option<String>,
        #[arg(long, value_delimiter = ',')]
        devices: Vec<i32>,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 18000)]
        port: u16,
        /// Maximum context length (default: auto-resolved from model config capped by KV VRAM).
        #[arg(long)]
        max_context: Option<usize>,
        /// Maximum concurrent active sequences (default: VRAM-aware auto, up to 64).
        #[arg(long)]
        max_concurrency: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        prefill_chunk: usize,
        /// KV codec: fp16, int8, fp8, nvfp4, tq4_nc, or k8v4 (K INT8 + V NVFP4, global layers only).
        #[arg(long, default_value = "fp16")]
        kv_codec: String,
        #[arg(long, default_value_t = 0.90)]
        gpu_memory_util: f32,
        /// Optional minimum SM clock gate in MHz (omitted: warn on idle P8 GPUs without refusing startup).
        #[arg(long)]
        min_sm_clock: Option<i32>,
        /// Force greedy sampling (temperature=0.0) when clients omit sampling params, ignoring generation_config.json.
        #[arg(long)]
        default_greedy: bool,
        /// Optional default JSON object merged under per-request `chat_template_kwargs` (request wins), e.g. `{"enable_thinking":true,"reasoning_effort":"medium"}`.
        #[arg(long, value_name = "JSON")]
        default_chat_template_kwargs: Option<String>,
        /// Draft width (default 7 with DFlash2, 4 otherwise). Set 0 to opt out.
        #[arg(long)]
        mtp_steps: Option<usize>,
        /// Unified L2 pinned CPU RAM budget in GiB for HiCache + Active Sparse Host KV (omitted: auto lazy State-Only L2; 0 disables all L2 offload).
        #[arg(long)]
        hicache_gb: Option<f32>,
        /// Disable adaptive dynamic speculative width (default: enabled for serve).
        #[arg(long)]
        no_spec_dynamic: bool,
        /// Turn the prefix cache off.
        #[arg(long)]
        no_prefix_cache: bool,
        #[arg(long)]
        no_cudagraph: bool,
        #[arg(long)]
        no_repack_qpn2: bool,
        #[arg(long)]
        no_strict: bool,
        /// Optional Bearer / x-api-key authentication secret (skips /health, /ready, /metrics).
        #[arg(long)]
        api_key: Option<String>,
        /// Optional OTLP/HTTP JSON trace endpoint (falls back to OTEL_EXPORTER_OTLP_ENDPOINT at startup).
        #[arg(long)]
        otel_endpoint: Option<String>,
        /// Optional cap when clients omit max_tokens (default: full remaining context).
        #[arg(long)]
        default_max_tokens: Option<usize>,
        /// Comma-separated directory allowlist for `file://` multimodal media reads (disabled if empty).
        #[arg(long, value_delimiter = ',')]
        allowed_local_media_path: Vec<PathBuf>,
        /// Allow fetching remote `http(s)://` media URLs from loopback/private RFC1918 hosts (default: blocked).
        #[arg(long)]
        allow_private_media_urls: bool,
        /// CORS `Access-Control-Allow-Origin` header value (default: `*`; pass `none` to disable).
        #[arg(long)]
        cors_allow_origin: Option<String>,
        #[command(flatten)]
        audio: Box<AudioCliArgs>,
        /// Maximum HTTP request body size in MiB (default: 32).
        #[arg(long, default_value_t = 32)]
        max_body_mb: usize,
        /// Maximum concurrent in-flight/queued requests before HTTP 429 rejection (default: 256).
        #[arg(long, default_value_t = 256)]
        max_queue_depth: usize,
        /// Per-request generation timeout in seconds before HTTP 504 cancellation (default: 3000).
        #[arg(long, default_value_t = 3000)]
        request_timeout_s: u64,
        /// Preload one or more LoRA adapters at startup (`NAME=PATH`, repeatable).
        #[arg(long = "lora", value_name = "NAME=PATH")]
        lora: Vec<String>,
        /// Comma-separated Prefill cluster URLs for `--pd-role decode` (e.g. http://127.0.0.1:18000).
        #[arg(long, value_delimiter = ',')]
        pd_prefill: Vec<String>,
        /// Minimum prompt tokens to offload to remote Prefill in `--pd-role decode` mode (default: 0 = all).
        #[arg(long, default_value_t = 0)]
        pd_min_prompt: usize,
        #[command(flatten)]
        scheduler: SchedulerCliArgs,
    },

    /// Launch SGLang-style Prefix-Aware DP or Disaggregated PD Load Balancer (`--workers` or `--prefill` + `--decode`).
    Router {
        /// Comma-separated list of colocated DP worker base URLs (e.g. http://10.10.3.11:18000,http://10.10.3.12:18000).
        #[arg(long, value_delimiter = ',', required_unless_present_any = ["prefill", "decode"])]
        workers: Vec<String>,
        /// Comma-separated list of Prefill cluster base URLs for disaggregated PD routing.
        #[arg(long, value_delimiter = ',')]
        prefill: Vec<String>,
        /// Comma-separated list of Decode cluster base URLs for disaggregated PD routing.
        #[arg(long, value_delimiter = ',')]
        decode: Vec<String>,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 18000)]
        port: u16,
        /// Optional Bearer / x-api-key authentication secret.
        #[arg(long)]
        api_key: Option<String>,
        /// Optional tokenizer.json or model directory for exact token_chain_v1 radix-digest alignment.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Background worker /ready health-check interval in seconds (default: 5).
        #[arg(long, default_value_t = 5)]
        health_interval_secs: u64,
        /// Load delta threshold (max_load - min_load) above which least-loaded overrides prefix affinity.
        #[arg(long, default_value_t = 4)]
        balance_threshold: usize,
        /// Maximum HTTP request body size in MiB (default: 32).
        #[arg(long, default_value_t = 32)]
        max_body_mb: usize,
        /// Upstream proxy request timeout in seconds (default: 3000).
        #[arg(long, default_value_t = 3000)]
        request_timeout_s: u64,
    },
}

/// Parse a `--default-chat-template-kwargs <JSON>` CLI flag into a JSON object map.
pub(crate) fn parse_default_chat_template_kwargs(
    raw: &str,
) -> anyhow::Result<serde_json::Map<String, serde_json::Value>> {
    let val: serde_json::Value = serde_json::from_str(raw).map_err(|err| {
        anyhow::anyhow!(
            "invalid --default-chat-template-kwargs JSON '{raw}': {err} (expected a JSON object, e.g. '{{\"reasoning_effort\":\"medium\"}}')"
        )
    })?;
    match val {
        serde_json::Value::Object(map) => Ok(map),
        _ => anyhow::bail!(
            "invalid --default-chat-template-kwargs '{raw}': expected a JSON object, e.g. '{{\"reasoning_effort\":\"medium\"}}'"
        ),
    }
}

/// Parse a `--lora NAME=PATH` CLI specification into `(adapter_name, adapter_dir)`.
pub(crate) fn parse_lora_spec(spec: &str) -> anyhow::Result<(String, PathBuf)> {
    let Some((raw_name, raw_path)) = spec.split_once('=') else {
        anyhow::bail!(
            "invalid --lora specification '{spec}': expected NAME=PATH (e.g. --lora sql=/path/to/lora)"
        );
    };
    let name = raw_name.trim();
    let path = raw_path.trim();
    if name.is_empty() {
        anyhow::bail!("invalid --lora specification '{spec}': adapter name must not be empty");
    }
    if path.is_empty() {
        anyhow::bail!("invalid --lora specification '{spec}': adapter path must not be empty");
    }
    Ok((name.to_string(), PathBuf::from(path)))
}

/// Resolves `--max-concurrency` for `onecat plan` and `onecat serve`.
///
/// - Omitted (`None`): returns `0`, letting `SM70ExecutionPlan::resolve` pick the highest healthy
///   VRAM-aware concurrency (up to 64) without starving context or GDN prefix snapshots.
/// - Explicit (`Some(n)`): validates `n >= 1` and passes `n` verbatim (never silently downgraded).
pub(crate) fn resolve_explicit_or_auto_concurrency(
    max_concurrency: Option<usize>,
) -> anyhow::Result<usize> {
    match max_concurrency {
        None => Ok(0),
        Some(0) => anyhow::bail!(
            "--max-concurrency must be >= 1 (omit --max-concurrency for VRAM-aware auto)"
        ),
        Some(n) => Ok(n),
    }
}

/// Resolves the engine resource concurrency cap for `onecat bench`.
///
/// - When `--max-concurrency <N>` is explicitly passed, requires `N >= concurrency` and uses `N`
///   directly so KV/GDN/CUDA-graph budgeting matches `onecat serve --max-concurrency N`.
/// - When omitted, preserves the backward-compatible `concurrency.max(16)` default.
pub(crate) fn resolve_bench_max_concurrency(
    concurrency: usize,
    max_concurrency: Option<usize>,
) -> anyhow::Result<usize> {
    anyhow::ensure!(
        concurrency > 0,
        "bench requires --concurrency >= 1 (got {concurrency})"
    );
    match max_concurrency {
        Some(cap) => {
            anyhow::ensure!(
                cap >= concurrency,
                "bench --max-concurrency ({cap}) must be >= --concurrency ({concurrency})"
            );
            Ok(cap)
        }
        None => Ok(concurrency.max(16)),
    }
}

/// Validates and resolves `--max-context` for `onecat bench` with exact `onecat serve` parity.
pub(crate) fn resolve_bench_max_context(
    max_context: Option<usize>,
    prefill_lens: &[usize],
    decode_steps: usize,
) -> anyhow::Result<usize> {
    anyhow::ensure!(
        decode_steps >= 2 && !prefill_lens.is_empty() && !prefill_lens.contains(&0),
        "bench requires --decode-steps >= 2 and positive --prefill-lens"
    );
    match max_context {
        None | Some(0) => Ok(0),
        Some(n) => {
            let max_prefill = prefill_lens.iter().copied().max().unwrap_or(0);
            let min_needed = max_prefill.saturating_add(decode_steps);
            anyhow::ensure!(
                n >= min_needed,
                "bench --max-context ({n}) must be >= max --prefill-lens ({max_prefill}) + --decode-steps ({decode_steps}) = {min_needed}"
            );
            Ok(n)
        }
    }
}

#[cfg(test)]
#[path = "cli_stage_args_tests.rs"]
mod stage_tests;
#[cfg(test)]
#[path = "cli_args_tests.rs"]
mod tests;
